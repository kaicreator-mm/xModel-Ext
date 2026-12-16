# ST05 — scoped Model Inspector engineering completion

R4.3 / #48. Reuse M01 registry, local approved-root service and existing M02 native eligibility. Add metadata-only inspection of Safetensors headers, no weight payload reads, tensor allocations, native model loads or downloads. Report common config aliases, Dense/MoE indications, layer/module distributions, tensor storage elements and payload bytes, observed LoRA module names and layer/expert pruning candidates. FP32/FP16/BF16 weight-only estimates when floating metadata is available; never substitute stored elements for deduplicated unique or active parameters, and never imply peak VRAM. All method routes remain non-runnable until actual qualification. GGUF and unsupported formats retain partial status rather than false parameter totals. Existing native GGUF probe remains separate.

## Attempts and evidence
- Actual CPU micro-fixtures: Dense (112 stored elements, 224 payload bytes), MoE (two observed expert indices), header-only GGUF without config, truncated Safetensors payload. 4/4 Inspector tests passed; 10/10 existing registry tests passed; service/API py_compile passed. Job job_01M9Z3Y88S00TCQF7EHKFXTG02.
- Actual frontend production build and 17/17 regression tests passed (job_01M9Z40E6D00H8P336SEFCCQRB). Existing bundle-size warning retained; UI API contract test checks non-runnable report. HTTP/browser runtime not tested (jump host lacks FastAPI), belongs to UX01.
- No provider call, model download/load, actual pruning/training or GPU consumption. ST05 acceptance limited to representative structure metadata and conservative method candidacy, not backend or actual model qualification.

## Reusable experience
1. Read tensor headers and verify shape/offset/payload bounds, unique names and optional shard index assignment rather than loading tensors; separate metadata validity from weight integrity.
2. Keep stored elements, actual unique parameters, active parameters, artifact bytes and peak memory separate. Packed/quantized tensors and missing configuration must not yield deceptive parameter or memory estimates.
3. Naming-based LoRA and pruning hints are hypotheses; architectures and runtime support vary, and a listed candidate is not executable. Reuse registry and existing API instead of another model loader.
4. CPU fixture verification can progress while GPU is occupied. Keep GGUF unsupported distribution explicit; extend native metadata and Advisor consumption only where required. ST06 consumes inspection/compatibility evidence next; selected backend actual tests remain ST01–04 / X01 as appropriate.

DAG ST05 COMPLETE_SCOPED, R4.3 2/16, original qualification 10/16 unchanged.
