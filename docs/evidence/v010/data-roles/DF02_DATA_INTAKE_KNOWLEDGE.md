# DF02 — scoped data intake and knowledge retrieval

R4.3 / #48. Reuse PR44 CPU FIT retrieval and PR45 HF/OPUS public metadata discovery; no duplicate retrieval engine or external automatic download. Add local JSONL, JSON arrays, CSV and optional native PyArrow Parquet table reader, column inventory, mapping preview, rejected-row reasons, explicit save and candidate handoff. Translation and instruction schema supported; optional group and factory stratum mappings, FIT-only or unlabeled source, never relabel other roles. Bound source SHA and mapping identity between preview and commit. Content-addressed JSONL saved atomically with hash revalidation on reuse in project scope. Local knowledge TXT/Markdown retrieval with character offsets, source/chunk identity and BM25-like character terms; no automatic teacher transmission. UI includes field selection and saved-candidate handoff to Dataset Factory.

## Attempts
- Initial 4 actual tests passed and 1 native Parquet test skipped (missing PyArrow); service/API compilation passed: job_01M9Z4HWST00B2QNK16YN4ZXHK.
- Self-check identified partial-write and reuse-drift gaps; implemented atomic same-directory publication and content hash verification, added actual drift checks. Final 4 passed / 1 skipped, service/API compilation passed: job_01M9Z4KK3E00MV003TDP5DY9YV.
- Actual frontend production build and 18/18 tests passed: job_01M9Z4NN60000QMNPCMX2YEPHB. Known bundle-size warning. API contract test is controlled, not real HTTP/browser execution.
- Actual CSV, JSON, JSONL, mapping/rejection and idempotence, mutation rejection, knowledge retrieval and role isolation. Parquet code exists but runtime remains unverified (missing native dependency). No paid API, remote corpus download, model acquisition/load, training or GPU.

## Reusable experience
1. Separate source discovery from explicit data intake; metadata candidates must not become qualified data.
2. Provide schema/column preview before mapping; bind source content plus exact mapping to prevent preview-to-save drift.
3. Preserve explicit group/stratum fields and record origin/hash; unknown grouping is a structural candidate, not independent scenario evidence.
4. Use atomic content-addressed assets and validate hash on reuse rather than mutable filenames. This supports Dataset Factory reuse and future DF06 registry.
5. Knowledge retrieval should return attributable chunks without sending source contents to teacher automatically; DF03 will own explicit grounding inputs, DF04 quality.
6. Actual unavailable optional backends remain visibly unverified, do not install heavy dependencies on the jump host.

DF02 COMPLETE_SCOPED for representative local intake, mapping, save, discovery and retrieval acceptance. Parquet native route, broad document formats, public corpus import and actual HTTP/browser verification are not claimed complete. Native Parquet validation remains open; UX01 real HTTP/browser work pending. R4.3 3/16; original qualification 10/16 unchanged.

## V100 supplementary native verification (2026-12-16)
- Existing reverse SSH reachable (job_01M9Z513FN00C9HBPWMANSP4C8); GPU observed 13477/16384 MiB, 53% utilization, not disturbed. Default Python and discovered existing venvs did not contain PyArrow/FastAPI/Datasets. Host Python 3.14.4; project requires >=3.12,<3.14. Disk 47 GiB free, 97% used; avoid installing model/large environment.
- Isolated wheel-only PyArrow 26.0.1 / NumPy 2.5.5 install succeeded on V100 host, job_01M9Z5CCGK00358QSP4SMN2DS7. No GPU or changes to existing environment. Exact DF02 files staged from DF03 implementation head (DF02 unchanged). Actual 5/5 intake tests incl Parquet passed, job_01M9Z5EGYB00P2V92TVWMEABWF, CUDA_VISIBLE_DEVICES empty and single-thread CPU; temp test directory/dependencies removed on exit. This supersedes prior missing-PyArrow skip as native functional evidence, not supported-interpreter/locked runtime qualification. HTTP/browser and exact supported Python remain open for UX01.
