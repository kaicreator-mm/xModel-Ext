# Dataset Factory — demand-driven FIT candidates
R4.1/R4.2, D03 CPU tooling increment. Independent from selected student model, GPU and training. Uses the existing DeepSeek adapter, persistent dataset-builder plans/batches, service and UI; no parallel orchestration system.

## Demand contract
- Domain, task brief, schema (translation or instruction), consumer recipe reference, named strata with descriptions, direction (zh-my/my-zh or null for instruction) and target group counts.
- Optional explicitly selected FIT-only JSONL (<=16MiB, <=10k rows) with factory_stratum labels; unlabeled rows count toward exact input exclusion, not coverage. Each existing group is counted at most once per direction/stratum; repeated input is not extra coverage. Existing text stays local, only requirements enter the teacher prompt.
- Round-robin allocate a bounded new-candidate allowance across unmet strata, then split into <=8-row batches. Expose planned/remaining/unplanned gaps, zero-gap plans invoke no provider. Recipe reference is descriptive lineage, not authenticated Recipe execution authorization.
- Exact source digest, normalized input digests (internal), teacher/route and batch prompt bound into immutable plan. Generated rows carry factory_stratum, recipe_ref and provider evidence digest; preserve v1 plans and exports. Existing data and generated candidates are not automatically qualified.
- Explicit approved fixed-index window of 1..4 batches, persistent batch claim, no replay of completed/in-flight calls. Stop window on partial/failed receipt. Next pending batch requires a new explicit action. No background worker or automatic billable retry. Existing 80-new-row limit retained; target groups can exceed this and residual gaps are shown.
- Structural group coverage is based on declared labels, not semantic proof. Future: automatic follow-up gap refill, near duplicate/semantic evaluator, retrieval-conditioned examples, native Recipe consumption, large asynchronous queue and alternative teacher routes. No claims of teacher quality or real model qualification.

## Actual tests
- Job job_01M9Z17WBY00CGZAS2WRJQR10B: 6/6 builder tests PASS, service/API syntax PASS. Exercises actual SQLite and controlled DeepSeek transport, cross-direction quota allocation, existing-data reuse and exclusion, zero-gap, fixed window replay, prior v1 compatibility.
- Job job_01M9Z19S0000F7DB5569S3F4PV: frontend actual offline production build +14/14 tests PASS; known bundle warning remains.
- HTTP TestClient runtime not run: current jump host lacks FastAPI. No live billable API or model/GPU use. No new qualification or DAG closure.

## Transferred lessons
- [DF_MT_CORPUS_LOCAL_ADMISSION_LESSONS.md](DF_MT_CORPUS_LOCAL_ADMISSION_LESSONS.md): existing-corpus admission on Hy-MT3 (V1 → V1.1, 33,416 records) — intake re-verification, one-matrix reporting, consumer-loader contract with negative tests, row-level review records, template-cluster repair, delta ledger and hash-keyed merge contracts. Cross-project evidence; no Factory code was changed by it.
