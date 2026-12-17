# DF14 Dataset Studio browser validation

Label: `XMODEL_EXT_V010_R4_4_DF14_FACTORY_BROWSER_VALIDATION`
Branch: `task/v010-r4.4-df14-ui` (local worktree on V100 `cc@192.168.100.200`, `/tmp/xmodel-r44-df14`, base `d05aed0`). Local commits only; not pushed.

## Scope

Real Chromium browser run of the DF14 Dataset Studio panel against the existing FastAPI service and the real Vite dev server, same-origin `/api/v1` only. The teacher route was exercised through a controlled in-process local stub (`factory_browser_service.py`); no live credential, no external request, no GPU work, no state reuse across attempts (each service start creates a fresh temp state root and approved asset root).

## Environment

- Host: V100 `192.168.100.200`, existing Python venv `/home/cc/venvs/xmodel-ext-v010-volta` (FastAPI/uvicorn/datasets already present; `xmodel_ext` run from the checkout via `PYTHONPATH=src`).
- Frontend: Node 22.22.1, pnpm 10.34.5 via corepack (existing `package-lock.json` imported; `pnpm-lock.yaml`/`node_modules` kept untracked as in prior R4.2 validation).
- Browser: Playwright Chromium `160.0.8195.19`, Playwright 1.66.0 driver module from `/tmp/xmodel-r44-browser-runtime.20261217/node_modules/playwright` (installed outside the repo by the coordinator session; no browser download inside the repo).
- Service: `python tests/ui/integration/factory_browser_service.py --port 8765 --teacher on|off`; UI: `corepack pnpm@10.34.5 dev --port 41782 --strictPort` in `apps/web`.

## Commands and exact results (final tree under test)

- `corepack pnpm@10.34.5 test` → **36/36 PASS** (22 pre-existing + 10 typed factory-client tests + 4 model/behavior tests), duration 0.57 s.
- `corepack pnpm@10.34.5 exec tsc --noEmit` → clean, no output.
- `corepack pnpm@10.34.5 build` → Vite production build PASS in ~4.6 s; retained pre-existing >500 kB chunk warning.
- `node tests/ui/integration/factory_browser_smoke.mjs /tmp/xmodel-r44-browser-runtime.20261217/node_modules/playwright <asset root> <evidence dir> http://127.0.0.1:41782 --mode positive` → **PASS**, `BROWSER_FACTORY_PASS 160.0.8195.19`, run `a82ebfc5b591418582d5f941e97ad010`, plan `8fa6b6bcf353be4f…`, published candidate `0ead95c51dec4b88…`; 9 tracked API responses, zero page errors. Positive receipt: `positive/receipt.json`; screenshot `positive/factory-complete.png`; service log `positive/service.log`.
- Same script `--mode noteacher` against an unconfigured service → **PASS**, `BROWSER_FACTORY_NOTEACHER_PASS 160.0.8195.19`, plan `fb923aadb789aa1b…`, `remote_configured=false` rendered, run action disabled after approval checkbox, zero page errors. Receipt `noteacher/receipt.json`, screenshot `noteacher/noteacher.png`, service log `noteacher/service.log`.

Positive mode verified through the real UI: nine-method catalog (`scope=CANDIDATE_ONLY`), hash-verified FIT import (server-read SHA256 via `/data/columns`, `scope=TYPED_DATASET_VERSION`, `data_admission=UNKNOWN`), seed selection from the actual detail preview, output-kind/direction selection, exact plan preview (`planned_requests=2`, `remote_configured=true`), explicit approval, background run returning `run_id`, live polling to `已完成 4/4`, matched control, `CANDIDATE_ONLY`/`training_authorized=false` publication with persisted preview, exactly one persisted `SCOPED_SUCCESS` experience bound to the published version, and the evidence-only contribution card. No fabricated metrics are rendered anywhere; without persisted experience/assets the panel shows the explicit no-actual-evidence empty state.

Noteacher mode verified: cold-start text `启动、导入与资产浏览不依赖教师配置`, methods/import/detail/plan all usable, plan preview shows the `未配置` teacher tag, and the run button stays disabled with the gate text `服务端未配置教师路由；先在服务端配置后再执行`.

## Experience-driven comparison evidence

`factoryContribution` consumes the optional persisted `experience.evidence.comparison` object (DATA_CONTRIBUTION_CANDIDATE). It renders `adoption` verbatim, extracts actual nested `dev.metrics` and `retention.metrics` CHRF++ deltas, preserves negative values, and exposes only `comparison.feedback.requests` as next-FIT demand. Experiences without `evidence`, and assets without persisted report provenance, produce the explicit no-actual-evidence state. The initial implementation read only top-level numbers; this was caught during final integration and fixed with a real nested-report regression test.

## Actual DF13 contribution in production Chromium

The final integrated candidate was also tested with a production Vite preview and a fresh ApplicationService state root containing a byte-for-byte copy of the actual DF13 registry. Project `df13` was selected through the real project selector. No retraining, new metric, external request or provider stub was used.

- Actual comparison `cb37a2e9da35cfb1ead5749f6c72eedb1d905c772f82a8c5947e852967bd32a9`, evidence-rich experience `e24bde69fcf28ca557d28f4be6974310133817322ba9ca7771298458f58d2a9c`.
- Four asset versions and one evidence-rich experience loaded through the real APIs. Chromium displayed `adoption=NOT_DETERMINED`, all four actual nested deltas (`dev.my-zh=-3.2039388970192135`, `dev.zh-my=+0.08358668374543976`, `retention.my-zh=+0.5132123741944614`, `retention.zh-my=+1.3716153837940361`) and both next-FIT requests (`QUALITY_REGRESSION` count 12, `COMPLETION_GAP` count 3). Zero page errors; PASS.
- Receipt: `actual-contribution/receipt.json`, SHA256 `d8bb5987dc02c7aa52d726e150cf8a057f173dba0a2c93d594419240c7fe5ef7`. Screenshot: `actual-contribution/actual-contribution.png`, SHA256 `820772b9f13f9f1c4ffcdd8fa10779a6f9f1ee289199d0a9bfd49f99fa328ebf`.
- Reproducers: `tests/ui/integration/factory_contribution_service.py` and `factory_contribution_browser.mjs` accept repository/registry/evidence/module paths as arguments. Production build after the nested-delta fix passed again (36/36 UI tests and Vite build).

Additional retained attempts: two Playwright module-entrypoint import errors; one stale-port incident caused by a cleanup trap expanding empty PIDs (fixed with process-group cleanup); one no-project-selected diagnosis; one Antd project-option click instability (fixed by keyboard selection). None was counted as a browser PASS. The successful run used a fresh state root and ended with all service process groups stopped.

## Observed fixes during the runs

1. Real manifests carry `asset.operation_digest` as a 64-hex string (not an object) — client parser corrected and test fixture updated.
2. Parquet round-trip reorders row keys — detail/publication preview columns are now rendered in the contract order (id/group/role/origin/kind fields) instead of raw key order.
3. Composition budget (row_budget) above the candidate count is now a client-side gate reason (`组合预算不能大于候选数量`) shown before planning instead of a server 400.

## Boundary / what was NOT proven

- The teacher was a deterministic in-process stub; this validates UI wiring, polling, receipts and candidate-only presentation, not DeepSeek connectivity, cost behavior or translation quality.
- The actual contribution browser consumes the already-persisted DF13 comparison; it does not recompute scores or establish blind/scientific quality. Negative DEV my-zh remains visible and adoption remains NOT_DETERMINED.
- No push, no release claim; version-branch gates remain.
