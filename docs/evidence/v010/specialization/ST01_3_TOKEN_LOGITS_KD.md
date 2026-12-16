# ST01.3 — Token / Logits KD

ADS 4.19.0; exact base b71210d5d8f9cb5578388e6a6bd9baa6fe156b8e; 2026-12-16. Scoped completion effective on merge.

## Implemented

Fixed-sequence FIT supervision, exact declared local teacher/student tokenizer digest plus actual vocabulary/special-token and per-row tokenization equality; causal shift and completion mask reused from T01. Forward KL with temperature squared scaling and hard CE weighted by kd_weight. Native Transformers Trainer owns optimizer, scheduling and checkpoints; frozen eval teacher only participates through no-grad forward. Separate storage check, CPU FP32, causal model/vocabulary and memory estimate preflight; memory is a heuristic, not peak bound. Export with actual changed student weights, teacher unchanged/no gradient, digest and finite local reload.

Hosted DeepSeek logits unsupported by existing adapter; cross-tokenizer mapping not implemented. Caller/service authenticates loaded model identities and FIT admission; this adapter is engineering proof, no selected-model qualification. Translation-shaped data only, batch size one, no GPU or resume qualification, no full project regression. No domain-quality conclusion from tiny synthetic model losses.

## Attempts and experience

1. Exact branch/issue checked; GPU 14723 MiB / 62% occupied; existing TRL 1.18.0 exposes DistillationTrainer/Config, job_01M9ZKHB7F0034X2KY2JQA5GSZ. CPU single-thread offline execution, no GPU contention or downloads.
2. Inspected actual installed TRL signatures and loss, job_01M9ZKHSGN00A3BE1SK2XKDZBV; inspected _prepare_inputs, _generate_and_score_completions and chunked divergence, job_01M9ZKJAH900Y07KP0DZER5N7Y. This version generates student completions on policy; not a direct fixed-sequence replacement. Reuse Transformers Trainer with custom loss only, leave TRL online path for ST01.4; no duplicate optimizer engine.
3. Staged 12 inherited files via exact GitHub connector, hash verified in jobs job_01M9ZKJYPC00WZNDFF5BEK41M9, job_01M9ZKKDD800KX3R85BHVGXB4Y. No repeated clone failures.
4. Actual job_01M9ZKN31500DXAD529YXG3AD8 exit 0: compileall staged subset, 2/2 new tests, 5/5 inherited teacher probe. Mixed CE/KL, identical-distribution zero KL, hard CE equivalence, masked gradients, teacher detached, all-masked/nonfinite/mismatched shape rejection, local native two updates (loss 0.7885 then 0.7707; average 0.7796), teacher frozen hash and student changed hash, finite exported GPT2 reload. Insufficient memory, shared storage, vocabulary mismatch, declared tokenizer mismatch and hosted route HOLD.
5. Exact tested blobs token_kd.py e7e18744e1f909140fa25806411dd2d312d49e09; test_token_kd.py d9a760676c958350a03250c6d775c24c829c813d. No real paid calls or GPU run.

KEEP: native trainer and explicit FIT sequence alignment, temperature/KL, immutable evidence. ADAPT: distinguish fixed sequence and on-policy KD; defer broader backends to appropriate nodes. DROP: synthetic hosted logits, matching vocabulary size alone, rewriting scheduler or optimizer.
