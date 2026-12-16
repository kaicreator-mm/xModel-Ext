# U02 R4.2 native browser validation

Label: `XMODEL_EXT_V010_R4_2_U02_NATIVE_BROWSER_VALIDATION`

Date: 2026-12-16
Baseline PR #30 HEAD: `d5cab94f99575160a75cd20f27e8e9a464e57b5f`
Validated change set: the UI/test fixes and this evidence committed together on PR #30; the exact final commit SHA is the PR head and Issue #20 validation comment.

## Scope and environment

- Real FastAPI/W01 service on `cc` / `192.168.100.200`, using the existing `/home/cc/venvs/xmodel-ext-v010-volta` environment; no training environment rebuild.
- Python 3.13.18, torch 2.10.0+cu126, transformers 5.24.1, TRL 1.18.0, PEFT 0.21.2, datasets 5.2.0, FastAPI 0.121.3.
- `pip check`: `No broken requirements found`.
- Native execution used `CUDA_VISIBLE_DEVICES=""`, HF/Transformers/datasets offline flags, one CPU thread, and no pretrained weights. GPU remained `UNKNOWN` and unused.
- Real React 19.2 / Vite 7.2.2 UI, Node 24.21.0, pnpm 10.34.5. Existing `package-lock.json` was imported for pnpm; no dependency manifest change was needed.
- Real Chromium `151.0.7922.34`, driven by Playwright Python 1.66.0 from a separate temporary browser-runner venv. Existing Chromium was reused; no browser was downloaded.
- Every browser attempt used a fresh remote state root, SQLite database, run-artifact directory and explicitly approved synthetic asset root. No existing application workspace was used.
- The local Vite server reached the remote loopback API through an SSH loopback forward. Browser interactions always used the actual UI and same-origin API; no mock API or injected application state.

## Fixes made from actual observations

1. `tests/ui/integration/native_browser_smoke.py`
   - Wait for buttons to be visible and enabled before clicking; allow AntD loading-icon text in the accessible name instead of timing out on an exact name during rerender.
   - Capture DOM text, browser events and a screenshot on any failure.
   - Added positive local model discovery, empty JSONL, non-default UI parameters, idempotent repeat start, explicit unsupported external-resume text, both training arms, both score results, comparison and export result inspection.
   - Added regression assertions for no page exceptions, no AntD `rowKey` warning and no unexpected HTTP 404.
2. `apps/web/src/ToolWorkspace.tsx`
   - Replaced deprecated index-based AntD table keys with actual `model_id` and data-row `id` identities.
3. `apps/web/index.html`
   - Added an inline SVG favicon, eliminating the observed favicon HTTP 404 without a new asset request.

No FastAPI/workflow algorithm or frozen product contract was changed.

## Every actual attempt and resulting experience

| Attempt | Actual result | Experience / action |
| --- | --- | --- |
| Remote runtime probe | Native packages were present; Python Playwright was absent and `npm` was not on PATH. | Kept the native venv unchanged. Reused local Node/pnpm and existing Chromium; installed only the browser driver into a separate temporary venv. |
| Frontend dependency install | `pnpm import && pnpm install` succeeded with 92 packages. | Kept the existing npm lock as the dependency source; generated pnpm metadata was not committed. |
| FastAPI startup | First readiness curl raced process startup; subsequent check passed with empty projects, CPU AVAILABLE and GPU UNKNOWN. | Always poll the actual workspace and assert fresh state before browser execution. |
| Vite startup 1 | An extra `--` made pnpm/Vite ignore the requested port and select 5173. | Restarted with `pnpm dev --port 41782 --strictPort`; verified both UI and same-origin API. |
| In-app exploratory browser | DOM showed the created project, but one exploratory role click timed out; a screenshot was preserved under `attempts/`. | Did not use this tool path to bypass or claim the workflow. The required existing Chromium smoke remained the authoritative runner. |
| Browser smoke 01 | Project creation succeeded; empty-model scan returned HTTP 404. | MSYS converted `/home/cc/...` to `C:/Program Files/Git/home/...`. Confirmed with a minimal `sys.argv` probe; this was runner path corruption, not an API defect. |
| Browser smoke 02 | `MSYS_NO_PATHCONV=1` preserved Linux paths but left the local script as `/d/...`, producing `D:\d\...`; a selective conversion probe also failed to preserve the remote path. | Used native Windows paths for local script/evidence/executable and `MSYS_NO_PATHCONV=1` for remote Linux asset arguments. |
| Browser smoke 03 | Initial `暂无项目` assertion failed because smoke 01 had created a project. | Replaced the state root instead of deleting or reusing state. Every later run received a new isolated workspace. |
| Browser smoke 04 | After a successful empty scan, the second exact-role scan click timed out for 120 seconds. | Captured screenshots and accessibility state instead of force-clicking. |
| Diagnostic 01 | Screenshot and body text showed a visible enabled scan button while the immediate exact-role count was zero. | Identified an AntD loading/rerender accessible-name synchronization problem in the test. |
| Diagnostic 02 | Accessible-tree reads then showed one button; the denied scan returned HTTP 400 `path outside approved roots` and the UI alert was correct. | Added a shared visible+enabled button wait and loading-compatible role matching. No product workaround was added. |
| Expanded browser smoke 05 | PASS, run `42aa55fceb1244a08beb2520255a8859`, 11 stages. | Found an application-side AntD `rowKey(index)` deprecation warning; replaced both index keys with record identities. |
| Frontend test/build 01 | 6/6 Node tests passed; TypeScript and Vite production build passed in 12.66s. | Retained third-party `use client` and bundle-size warnings for visibility. |
| Native regression 01 | `pip check` passed; W01 native fixture 2/2 passed in 4.445s, including 11 stages and the second Recipe. | The inherited native toolchain remained intact. |
| Production browser 01 | PASS, run `58c4ddffcc204bcb931aa44476f5a593`, 11 stages; `rowKey` warning disappeared. | One favicon 404 remained, so an inline icon was added instead of accepting an unexplained console error. |
| Production build 02 | TypeScript and Vite build passed in 10.98s. | Rebuilt the actual bundle used for final acceptance. |
| Production browser 02 | **PASS**, run `0485713d50cc47f092a47eb008fd9ae4`, 11 stages. | `page_errors=[]`; console contains only the two intentional HTTP 400 negative cases. Final screenshots and receipts are in this directory. |

## Definitive browser result

- Project: `934e8a05b9d84ab3a7327bef78c47fb8` (`native-ui-c30d05ab`), created and selected through the UI.
- Plan: `b6b88399ca0d8f597bfb8d3343f269e966287c9ad927e5053bd8b9feb07942fa`.
- Run: `0485713d50cc47f092a47eb008fd9ae4`, `COMPLETE`, 11 persisted stages and 14 actual events.
- UI-supplied non-default parameters were preserved exactly: `rank=2`, `max_steps=4`, `max_new_tokens=3`, `learning_rate=0.0002`.
- Explicit confirmation was required before start; repeat start returned the same run id.
- Stage order: `baseline → teacher_baseline → teacher_qualify → generate → match → reference_sft → teacher_sft → score_reference → score_teacher → compare → export`.
- Empty model root returned zero records with a visible empty state. Positive discovery returned `tiny-local` / `LOCAL` / `CONDITIONAL_NATIVE_BACKEND_CHECK` from a locally constructed tiny safetensors fixture, without using it as a qualified selected model.
- Denied root returned HTTP 400 and visible `path outside approved roots` guidance.
- Empty JSONL returned HTTP 400 and visible `empty dataset` guidance. Valid JSONL preview showed two actual rows with FIT and DEV_SELECTION roles.
- GPU stayed visibly `UNKNOWN / selected route not qualified`; CPU was available and no busy lease remained after completion.
- Both LoRA arms displayed phase-one updates `[1,2]`, resumed updates `[3,4]`, four receipt updates and eight supervised next-token positions:
  - reference adapter: `197ee1991f172e3f153d3b58c20a50dc096a26b9ee9cd8a6f4ee9cda05ccfbb8`
  - teacher adapter: `c1e08dc1ed138852212c61287db5eae1c43b3778bc50296ecb2b6e85da62c352`
- Both score results were opened through the evaluation UI. Comparison was `comparable=true`, result digest `5432a8861a2832a361ceaa59ded69b460fa693762b14a0e029d5c4686bfb3fa1`.
- Teacher adapter export/reload produced finite logits of shape `[1,1,9]` through `CPU_FP32_FORWARD`; reload evidence digest `bf288beab9112c754b9970236657f49fb168d3c9a103e98c3e961835e3cd1cd3`.
- No browser page exception occurred. Final console errors are exactly the two expected HTTP 400 resource logs for denied-root and empty-data tests.

The screenshots were visually inspected as well as checked through DOM/accessibility assertions. See `initial.png`, `project.png`, `models*.png`, `data*.png`, `plan.png`, `run.png`, `reference_sft.png`, `teacher_sft.png`, `score_*.png`, `compare.png`, and `export.png`.

## Evidence index

- `receipt.json`: actual project, plan, run, browser, negative-case and console receipt.
- `reference_sft.json`, `teacher_sft.json`, `score_reference.json`, `score_teacher.json`, `compare.json`, `export.json`: verified stage results read through the UI.
- `browser-smoke.log`: definitive production browser PASS line.
- `frontend-test-build.log`: 6/6 tests and initial production build.
- `production-build.log`: definitive TypeScript/Vite production build.
- `native-regression.log`: pip check and W01 native 2/2 regression.
- `fastapi.log`: actual final HTTP service requests, including 11 stage result commits and result reads.
- `workspace-initial.json`, `workspace-complete.json`: fresh and completed CPU/GPU resource state.
- `native-environment.log`, `browser-environment.log`: actual runtime versions.
- `attempts/`: every failed/diagnostic browser log and diagnostic screenshot.

## Remaining technical gaps / non-claims

- The qualified path is the bounded synthetic CPU engineering fixture. The discovered local model is metadata evidence only; arbitrary selected-model training, pretrained-model quality and final domain usability remain unqualified.
- Start is synchronous. The UI truthfully reports that live in-flight progress is unavailable rather than simulating percentages; persisted status/results appear after the service returns.
- External interrupted-run cross-process resume is not provided or verified. Only the native internal 2→4 checkpoint resume was exercised. No external recovery support is claimed.
- GPU, distributed execution and production worker restart remain unverified.
- Vite retains third-party `use client` warnings and a large-chunk warning (about 1.1 MB JavaScript). These do not invalidate the tested flow but remain packaging/performance work.
- Required independent review and final selected-model V01 usability validation are separate gates; this evidence does not replace them.
