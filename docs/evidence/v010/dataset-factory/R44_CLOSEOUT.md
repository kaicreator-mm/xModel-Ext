# R4.4 Dataset Factory — engineering closeout

Status: `COMPLETE_SCOPED_ENGINEERING` (10/10), ADS 4.19.0. This is not a production release, live-teacher qualification, blind/scientific model-quality claim, or automatic data/model adoption.

## Exact closeout identity

- Final integration/evidence HEAD: `63aee817ec87da9bfa0a02a561d1c1e8d93b1409`, tree `268baed9a3fbfb90c513d7539863adeb751727f7`.
- Final code/browser-validation HEAD before evidence-only DAG recording: `d40f9abcebf092eb6b378a5a3fb1f0c833203c49`, tree `4f9dddb235cf44733a1c543c5bce6b2e332a9ba5`.
- Merged upstream checkpoints: DF12 PR81 merge `87efc8b4edef44f6b3e7ca1ce1940ca576ad16ee`; DF11 PR82 merge `a09e25c8b5e4abfd2b14e992ffd6e74bc71e0367`; DF13 PR83 merge `96b5e1c595dd5417cef0f51ed98f4b7464163f8f`.
- Required review: DF12 and DF11 exact-head independent COMMENT PASS. GitHub self-APPROVE was unavailable and is not claimed; canonical separate reviewer attribution is recorded on the PRs. Recommended review for DF13/DF14 was explicitly skipped, not marked PASS.

## Final V100 validation tuple

Host `192.168.100.200`, existing `~/venvs/xmodel-ext-v010-volta`, Node 22.22.1 / pnpm 10.34.5, Playwright Chromium 160.0.8195.19. No live teacher request, paid call, model download, or unrelated GPU-job termination.

- Full explicit-module Python regression on isolated CPU (`CUDA_VISIBLE_DEVICES=""`): **297/297 PASS**. Log SHA256 `f53b532b7c321e0705b9e76d843269f82df676480f1fccd71c488f552ff043ec`.
- UI: **36/36 PASS**; `tsc --noEmit` clean; Vite production build PASS. Bundle `index-BijBpk1G.js` SHA256 `f955da32f0845f66086e72149ef69c8f5d2e5c2ad5f0c35cd1501a7d8e12977b`; CSS SHA256 `3c92ba502e95cb2526fd658c24e3d5d444f907418ae98c6a5e8eaebb45b69d25`. Existing chunk-size warning retained.
- Real Chromium positive controlled-provider flow: PASS; no-teacher cold start/import/plan/run-disabled flow: PASS; production actual-DF13 contribution rendering: PASS. See `docs/evidence/v010/ui/factory-browser/VALIDATION.md` and receipts/screenshots.
- Actual contribution receipt SHA256 `d8bb5987dc02c7aa52d726e150cf8a057f173dba0a2c93d594419240c7fe5ef7`; screenshot SHA256 `820772b9f13f9f1c4ffcdd8fa10779a6f9f1ee289199d0a9bfd49f99fa328ebf`.
- Typed Parquet assets were actually written/reloaded in the factory, registry, DF13 and API tests. Cross-project, role, lineage, matched-control, damaged-checkpoint and terminal-replay checks are included.
- Final smoke ports 8765/41782 are released. The actual DF13 run ended at GPU 0 MiB. A separate mt-pruning job later occupied the GPU and was left untouched.

## Actual model result

DF13 is actual two-arm LoRA training/evaluation, not a declared receipt fixture. Both FP32 arms completed 60 updates with 2208/2331 supervised tokens and finite adapter reload. Outer `compare_data_arms()` returned `comparable=true`.

DEV my-zh CHRF++ changed by **-3.203939** (negative), DEV zh-my by +0.083587; separate RETENTION deltas were +0.513212 and +1.371615. No overall improvement is claimed. `adoption=NOT_DETERMINED`; next-FIT requests are DEV-only aggregates with no reference/output text. Full evidence and FP16 failure attempts: `R44_DF13_MATCHED_EVOLUTION.md`.

## Retained engineering attempts and recovery lessons

- Invalid patch hunks, a wrong event-order assertion, and an initially missing registry parent were fixed and rerun; no failing result was rewritten as PASS.
- Full-test discovery attempts using `-t .`, default discovery and incomplete helper paths produced import errors/0 tests and were rejected. Final invocation explicitly loads every `test_*.py` with all helper directories.
- Background dispatch initially raced fast failures; run-id semantics were corrected. DF11 independent review also led to INTERRUPTED resume, per-stage heartbeat, request-key timeout recovery and pre-dispatch retry-budget rejection in the final integration.
- Chromium installation first hit a missing corepack pnpm default; the existing pnpm 10.34.5 route succeeded and actual Chromium launch was verified. Browser module-import, stale-port cleanup, project-selection and Antd option failures were retained and corrected; only the final actual runs are PASS.
- The first actual-contribution UI implementation read only top-level numeric deltas. A real nested DF13 report exposed the gap; `dev.metrics`/`retention.metrics` extraction now has regression coverage and production-browser proof, including negative deltas.
- The final unconstrained Python run failed with 2 failures + 4 errors when another authorized mt-pruning job used 16050 MiB GPU. Log SHA256 `1d176674a825905e200a7321383a379133bc6cc0ece7b22534a6b315c597d4cc`. The job was not killed or altered. The separate explicit CPU tuple then passed 297/297; this is an execution-environment distinction, not a hidden product fix.

## DAG and scope

`task-dag-r4.4-dataset-factory.json` reads `COMPLETE_SCOPED_ENGINEERING`, `toolchain_completed=10`, with every node `COMPLETE_SCOPED` and node-specific evidence. Dependencies and frozen scope were not redesigned. The original application/release qualification remains separate.

Not proven: live DeepSeek connectivity/cost, production admission, blind model generalization, overall data-quality improvement, multi-host worker contention, or a release-ready candidate. Historical success and persisted experience never imply training authorization.
