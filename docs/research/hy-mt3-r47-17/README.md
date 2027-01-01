# R47-HyMT3-A85-A88 — Hy-MT3 1.8B, knowledge composition (R47.17)

Private evidence package. Public Git carries desensitized scripts, result summaries and this README.

## Identity

| item | value |
|---|---|
| round / tasks | R47.17 / A85–A88 |
| work base | `20a80d9` (planning `b6899a7`) |
| base model model.safetensors | `60f9eeed302c887606f4fee9e96a3113b751123a5132651fdcfd39f2a82bf9f6` |
| upstream | R47.16 G16 (`a81_84/sites.json`): non-readout qualified site required by `hy-mt3-r47-dag.json` `skip_on_negative.G16` |
| hardware | V100 host, CPU only, nice 15, 4 threads |

## Gate status

**Gate: G16 passed at L23 prediction (non-readout; source-position effect zero, see R47.16) -> A85–A88 executed.**
**G17 decision: COMPOSITION_PASSES (every seed).**

A85: 9 fits at the same site (L23 prediction): currency R1 and unit R1 (8192 parameters each) and joint R2 (16384), seeds 47/83/131,
same 48 phrases / 24 steps / AdamW 0.003 / clip 1; train accuracy 63/63 (currency terms), 48/48 (unit terms), 111/111 (joint) at every seed.
D17 locked (128 items: 64 cross in a new template `{dur} အတွက် {amt} လိုတယ်။` / `{amt} လိုတယ် {dur} အတွက်။` (need amt for dur), 16 currency-only,
16 unit-only, 16 conflict — 12 R47.14 + 4 new —, 16 retain reused from D15; overlap with D15 for new sets = 0).

A86/D17 pass counts (out of 64 / 16 / 16 / 16 / 16):

| seed | method | cross | cur-only | unit-only | conflict | retain |
|---|---|---|---|---|---|---|
| all | base | 17 | 8 | 15 | 0 | 16 |
| 47 / 83 / 131 | cur R1 only | 41 / 41 / 41 | 16 | 12 / 14 / 12 | 15 / 16 / 15 | 16 |
| 47 / 83 / 131 | unit R1 only | 21 / 21 / 21 | 8 | 16 | 1 / 1 / 1 | 16 |
| 47 / 83 / 131 | **sum (domain-gated = sum-all at a prediction site)** | **53 / 52 / 54** | 16 | 16 | 16 / 15 / 15 | 16 |
| 47 / 83 / 131 | joint R2 | 51 / 50 / 52 | 16 | 16 | 15 / 15 / 16 | 16 |

- **Composition works where single modules do**: cur-only alone fixes currency (16/16) and lifts cross 17→41; unit-only alone fixes unit (16/16) but
  lifts cross only 17→21; loaded together they reach 53/52/54 — better than the same-site joint R2 (51/50/52) by +2 at every seed (G17 threshold −1).
  Both singles right on 17/16/17 cross items → the combination breaks 0/1/0 of them (x511 only, seed 83; the single-right-combined-wrong list).
- Cross residual failures under the sum are mostly undetermined (`需要207泰铢，53分钟。` — number and term bound but no pay verb; left to the lead), not role errors.
- Reverse loading order gives byte-identical outputs at every seed (`reverse_equivalent` true); unloading returns the exact base outputs (0 retain changes,
  embedding weight digest unchanged: `unload_hash identical`).
- A87 protection: retention subspace from training-side activations of the site only (48 rows, SVD rank 16 fixed before testing; energy 95.5 %).
  Projecting the adapter columns onto the complement leaves 42–56 % relative residual (cos with the subspace 0.42–0.56 — the patches point partly along the
  retention subspace); projected adapters keep 0 retain changes and lose a few conflict items (15/11/14 vs raw 16/15/15). No protection benefit to claim.
- Answer to the round's questions: (1) two individually correct modules still combine correctly (0–1 lost of 16–17); (2) loading order does not change
  the result (identical); (3) cross-domain interference is not eliminated — it is absent for this orthogonal pair (currency vs unit words) but the
  remaining cross errors (11 of 64) and the ±2 conflict differences remain; (4) full unload restores the original model exactly.
- Honest caveat: all of this is at the **L23 prediction-position decision state**, a readout-like site 8 layers before the head — not a source-position
  knowledge module. The G16/G17 gates admit it; the mechanism claim stays limited to "this late decision state can be edited by additive Rank-1/2 operators
  that compose additively and unload exactly".

## Scope (if run)

- A85: at the single G16 site, per seed (47/83/131): currency Rank-1, unit Rank-1, joint Rank-2 (same 48-phrase protocol,
  24 steps, AdamW 0.003, clip 1; each R1 fires only on its own domain's indexed-term spans, joint on all); D17 locked.
- A86: D17 (128 items: 64 cross, 16 currency-only, 16 unit-only, 16 conflict, 16 retain) — single-on / direct sum
  (domain-gated and all-span) / joint; list ids where singles were right and the combination is wrong.
- A87: retention subspace from training-side activations of the site only (SVD, fixed k = 16), bidirectional projection of the
  patch columns, reverse-order loading, conflict set, unload hash (embedding weight digest before/after).
- A88: G17 — per seed composition vs same-site joint on the 64 cross (≥ −1), no new critical error in single domains,
  reverse-order equivalence, exact unload → pass; failure closes this composition only.

## Verify

```
sha256sum -c SHA256SUMS
```
