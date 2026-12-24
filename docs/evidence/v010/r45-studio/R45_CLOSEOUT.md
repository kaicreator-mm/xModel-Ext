# R4.5 Studio integration and scoped engineering closeout

Tracking: #88 / PR #90. Scope: implementation and engineering validation only; not a product release, model adoption, data admission, scientific quality result, or independent-review verdict.

## Exact implementation subject

- Baseline: `6121bd27d1dc70e9aea483ebf9f789943ead8ca7`.
- Implementation HEAD: `9bf5c38c7ab3a4f13a0d6e35791d048c2831fe63`.
- Tree: `95bf441136c5cd8c9d0c05bf561b8c493db7ef92`.
- Target: `version/v0.1.0`; task branch `task/xModel-Ext-i88-k3`.
- Merged version SHA: `bc932e8984907b7204390202bd0c563a3e7dc66c` (PR #90, merged 2026-12-24T00:35:19Z).
- Commits: `31e56ea`, `271dd82`, `632d710`, `091aab5`, `901d8d8`, `a7e6aa2`, `8150b06`, `309dee8`, `02fa7f8`, `485757d`, `5845011`, `9bf5c38`.
- Product Freeze #1/7728788304 is unchanged. Six-direction work is isolated engineering only.

## Final validation tuple at the implementation HEAD

- Linux x86_64, V100 worker CPU-only (`CUDA_VISIBLE_DEVICES=""`), Python 3.13.18, Torch 2.10.0+cu126, Transformers 5.24.1, datasets 5.2.0, sacrebleu 2.6.0.
- Explicit `tests/run_full_suite.py`: **80 files / 573 tests, 573 PASS, 0 failures, 0 errors, 0 skipped**.
- Linux log SHA256: `c986e6812fe73452f91a283846b94d1aca34a639346ca52def5303222b0f0c07`.
- V100 Node 22.22.1 / pnpm 10.34.5: **90/90 UI PASS**; `tsc --noEmit` and Vite production build PASS. Existing AntD/chunk warnings only.
- Windows development tuple: full-suite platform limitation is limited to the four native `x86` quantization tests on a runtime exposing only `onednn`; the Linux tuple executes the complete suite. No test was skipped or weakened.
- Earlier failed attempts remain evidence: baseline CRLF/source-hash failures, Windows fsync error, missing native dependencies, Linux child import failures, structured-gate false positive, supervisor integration defects, DF13 scheduling defects, browser refresh confirmation defect, and transient Windows checkpoint rename failures. Each was fixed with regressions rather than hidden by retries.

## Node-by-node disposition

| Node | Disposition | Last successful evidence | Remaining boundary / recovery |
|---|---|---|---|
| T01 templates | COMPLETE_SCOPED candidate | Versioned templates, native editable fields/diffs/errors; contracts 98/98 including later suites | Recommended final review on exact HEAD |
| T02A corpus/registry | COMPLETE_SCOPED candidate | Real Arrow/Parquet roundtrip, startup-pinned admission, history backfill; T02A 15/15, related data 139/139 | Required final review |
| T02B preflight | COMPLETE_SCOPED candidate | Plan/model/tokenizer/LoRA/environment/freshness checks; 24/24 | Real GPU run is not implied |
| T06A experience isolation | COMPLETE_SCOPED candidate | 16 historical IDs, full P02/F02 mapping, external/method isolation, exact evidence bytes | Required final review |
| T03A run/recovery | COMPLETE_SCOPED candidate | Real Popen workers, native terminal verification, heartbeat, resume/no duplicate stages, Linux child fix, 131/131 workflow | Required final review |
| T03B Hy-MT training | **BLOCKED** | Real Hy-MT3 1.8B native preflight `23f54b40f3d592bbe049dc597cf574e31237edc28ced43e718d8bb3dfc6adae1`; 224 LoRA modules, 9,699,328 trainable parameters, M1/M2 planned tokens 1806/1870 | GPU occupied (about 10.8 GiB, 99–100% at Z01); no actual updates or matched evaluation. Resume with native-preflight/native-run on a free V100; fresh attempt roots only |
| T04A directional evaluation | COMPLETE_SCOPED candidate | Sentence/corpus chrF++, fixed denominators, semantic states, family intervals, DEV-only aggregate feedback; evaluation 47/47 | No new model-quality claim |
| T05A config/API/UI | COMPLETE_SCOPED candidate | Template/preflight APIs, field errors, stale invalidation; 31 backend contract tests and real FastAPI→TS fixtures | Run execution remained separately gated |
| T05B workbench | **BLOCKED** | Real Chromium fixture PASS: double-click one POST, refresh, comparison, negative archive, corrupt refusal, cancel, retry refusal, external-kill resume | Requires a real UI-submitted DF13 run after T03B; fixture is not V100 evidence |
| T06B parameter advice | **DEPENDENCY_BLOCKED** | Trusted-receipt advisor API/UI; API 15/15, UI 90/90; UNKNOWN without comparable local positive | Formal T05B dependency is blocked. No real hyperparameter recommendation was produced; synthetic persisted fixtures are explicitly not model evidence |
| T07A six-direction contract | **DEPENDENCY_BLOCKED** | Six-direction Parquet/Arrow, missing-edge/X-swap/role isolation; data 139/139, evaluation 36+ suites | Formal T05B dependency is blocked; no six-direction training admission was granted |
| T07B controlled six-direction validation | **BLOCKED** | Scoped planning, admission verification, three-arm contract, UI 83/83 at that checkpoint; actual training balance `NOT_ASSESSED` | No qualified six-direction FIT, no scoped GPU runner, GPU occupied. Exact recovery entrypoints are in `workflow.six_direction` and the UI |
| Z01 closeout | COMPLETE_SCOPED | PR #90 merged as `bc932e8984907b7204390202bd0c563a3e7dc66c`; independent review accepted the scoped implementation | T03B/T05B/T07B remain BLOCKED; T06B/T07A remain DEPENDENCY_BLOCKED; recovery stays open |

## Real Hy-MT3 native preflight

Subject `271dd827727f903bac36a4516f754fe8e97001b8`:

- Existing local Hy-MT3 1.8B, `HunYuanDenseV1ForCausalLM`, model digest `93467e6ec8c6169af49e4d290578040f05f6d5ef374e1fdb3678059ee2fe7509`.
- `native_preflight.json` SHA256 `5fac892e085f5b66f6a4799118175cd63d9d2ff2233a5c9557faf29d27da1d30`; state `READY_FOR_EXPLICIT_GPU_RUN`, reasons `[]`, `gpu_allocated=false`, `runnable=false`, `training_authorized=false`.
- Live V100 SM70/CUDA 12.6 dependency matrix PASS; FP32 `trl-peft-cuda-fp32-v1`.
- 224 matched modules, 9,699,328 trainable parameters; 64 sampled FIT label-mask checks passed. Planned tokens M1 1806 / M2 1870, tolerance 64, update tolerance 0.
- Existing 72 FIT / 24 DEV / 12 RETENTION engineering candidates; sealed INDEPENDENT_EVAL was not read. M0 is generation-only.
- Recovery is `NEW_ATTEMPT_ONLY`; no in-place DF13 checkpoint resume claim.

## Real browser fixture acceptance

Production build + same-origin FastAPI + Chromium 151.0.7922.34:

- Receipt SHA256 `17356fd23e1db6092abddca6c9f88e5f807d57d567bdaeb822476444e3be74ef`; native run/log binding SHA256 `9251144dc55cf20d774e6a4f3363a6a96f80e3cd1a47675c23066f59714251f0`.
- Double-click produced one POST/one run; refresh restored persisted polling. Comparison showed training, quality and adoption independently.
- Negative archive did not replace the base. New-process reload used a distinct child PID. Corrupt run/archive bytes hid success or returned HTTP 400.
- Cancel reached CANCELLED; retry without a verified checkpoint returned 400. Real worker kill reached INTERRUPTED and resume reached COMPLETE with 11 unique stage receipts.
- `page errors=[]`; negative HTTP probes were intentional. Thirteen screenshots and trace.zip were retained and final screenshots visually inspected.
- Evidence: `D:/xDev/_tmp/xModel-Ext-i88-k3/browser-fixture-8150b06-r2`. Fixture quality is NEGATIVE, not a model-quality win or V100 result.

## Evidence trust and remaining limitations

- Admission credentials are startup-bound; clients cannot supply verifier keys, trusted receipts, support flags, commands or environment snapshots.
- Numeric parameter suggestions require local persisted and cross-verified comparable positive evidence. External history and DF13 negative results are risk/counterexamples only. Current real native receipts are insufficient for a real numeric recommendation, so the preset remains UNKNOWN.
- Synthetic structured/persisted fixtures are test data, not model evidence. Filesystem/service-store trust is not an HMAC signature; trusted server writers and OS directory integrity are required.
- Six-direction synthetic contract flows are not training evidence. Actual training balance is `NOT_ASSESSED`; planned schedule balance is separate. Second-X quality transfer is `NOT_TESTED`.
- No new model-quality metric, blind/independent semantic evaluation, scientific improvement or adoption decision is claimed. Historical R4.4 DF13 negative my-zh result remains a negative result, not hidden by the new work.

## Recovery entrypoints

1. Free the V100 without terminating other jobs; rerun the exact native preflight. Use fresh attempt roots and `native-run --arm reference|teacher --dtype float32 --approve-gpu`; then `native-verify` and `native-recovery` for each arm. GPU allocation, training, reload and matched evaluation must be separately witnessed.
2. After T03B succeeds, use the workbench `/projects/{id}/runs` flow for the minimal real UI-submitted DF13 run, native log comparison, archive and new-process reload. T05B can then be reevaluated and T06B/T07A unblocked.
3. For six-direction work, supply checked direct-alignment FIT snapshots for all required edges, canonical Parquet and role partitions; configure `XMODEL_EXT_DIRECTIONAL_ADMISSION_KEY_HEX` or `XMODEL_EXT_DIRECTIONAL_ADMISSION_KEY_FILE` plus `XMODEL_EXT_DIRECTIONAL_ADMISSION_AUTHORITIES`; verify admission, then separately approve a native scoped worker. No such worker or assets exist in this closeout.

## Review and release boundary

Independent required review at `a768742` accepted all required nodes in scoped form; its two P2 findings were repaired and independently re-reviewed at `9bf5c38` with no new findings. The evidence-only successor `f2c81cf` was confirmed with `validation_impact=none`. PR #90 merged as `bc932e8984907b7204390202bd0c563a3e7dc66c` and the remote version ref was read back at the same SHA. T02A, T06A, T03A and T04A are `ACCEPT_SCOPED_ENGINEERING`; T03B and T07A remain blocked by their actual dependencies; T05B/T07B remain blocked. Recommended-scope review is consistent with that disposition, not self-approval. No release, production deployment, model replacement or full 13/13 completion is claimed. Z01 is COMPLETE_SCOPED with those blockers retained.
