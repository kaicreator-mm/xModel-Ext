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

## Experience-driven comparison evidence (schema-tolerant)

`factoryContribution` consumes, when present, an optional persisted `experience.evidence.comparison` object (DATA_CONTRIBUTION_CANDIDATE): it renders `adoption` verbatim (e.g. `NOT_DETERMINED`), lists all finite top-level numeric deltas (negative values rendered as-is, e.g. `my_zh_dev_delta: -3.203938897`), and exposes `comparison.feedback.requests` as the next-FIT demand list. Experiences without `evidence`, and assets without persisted report provenance, produce only the explicit no-actual-evidence empty state. Unit-tested in `tests/ui/integration/factory-studio.test.tsx`.

## Observed fixes during the runs

1. Real manifests carry `asset.operation_digest` as a 64-hex string (not an object) — client parser corrected and test fixture updated.
2. Parquet round-trip reorders row keys — detail/publication preview columns are now rendered in the contract order (id/group/role/origin/kind fields) instead of raw key order.
3. Composition budget (row_budget) above the candidate count is now a client-side gate reason (`组合预算不能大于候选数量`) shown before planning instead of a server 400.

## Boundary / what was NOT proven

- The teacher was a deterministic in-process stub; this validates UI wiring, polling, receipts and candidate-only presentation, not DeepSeek connectivity, cost behavior or translation quality.
- The under-test base `d05aed0` does not yet persist `experience.evidence.comparison`; that consumption is schema-tolerant and exercised only by unit tests until DF13 evidence lands in this base.
- No push, no release claim; version-branch gates remain.
